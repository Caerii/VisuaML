"""Check and benchmark the exact periodic observable signature."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter_ns
import unittest

import numpy as np

from periodic_observable_certificate import LinearCycle, certify_periodic, verify_divergence
from periodic_observable_signature import observable_signature, verify_signature

P = 17
OUT = Path(__file__).resolve().parents[1]/"evidence"/"periodic-observable-signature.json"


def equivalent(left, right, modulus=P):
    source, source_inputs = left
    target, target_inputs = right
    for phase in range(np.lcm(len(source_inputs), len(target_inputs))):
        result = certify_periodic(source, target, source_inputs[phase%len(source_inputs)],
                                  target_inputs[phase%len(target_inputs)], modulus=modulus,
                                  source_phase=int(phase), target_phase=int(phase))
        if not result.equivalent:
            assert verify_divergence(source, target, source_inputs[phase%len(source_inputs)],
                                     target_inputs[phase%len(target_inputs)], result, modulus=modulus,
                                     source_phase=int(phase), target_phase=int(phase))
            return False
    return True


def source(seed):
    rng = np.random.default_rng(702770+seed)
    return LinearCycle(tuple(rng.integers(0, P, size=(3, 3)) for _ in range(2)),
                       tuple(rng.integers(0, P, size=(2, 3)) for _ in range(2))), (
                       rng.integers(0, P, size=(3, 2)), rng.integers(0, P, size=(3, 2)))


def alternate(pair, seed, extra, repeat):
    old, injections = pair
    rng = np.random.default_rng(88651+seed)
    width = len(old.transitions[0])+extra
    gauge = np.eye(width, dtype=np.int64)
    inverse = gauge.copy()
    for _ in range(width*2):
        i,j = rng.choice(width, 2, replace=False)
        scale = int(rng.integers(1, P))
        gauge[i] = (gauge[i]+scale*gauge[j])%P
        inverse[:,j] = (inverse[:,j]-scale*inverse[:,i])%P
    assert np.array_equal(gauge @ inverse % P, np.eye(width, dtype=np.int64))
    original = len(old.transitions[0])
    transformed, views, starts = [], [], []
    for step, read, injection in zip(old.transitions*repeat, old.observations*repeat, injections*repeat, strict=True):
        # Extra state is driven by the public state and initial input. It
        # evolves but neither returns to public dynamics nor reaches outputs.
        matrix = rng.integers(0,P,size=(width,width))
        matrix[:original,:original] = step
        matrix[:original,original:] = 0
        view = np.pad(read,((0,0),(0,extra)))
        start = np.vstack((injection,rng.integers(0,P,size=(extra,injection.shape[1]))))
        transformed.append(gauge @ matrix @ inverse % P)
        views.append(view @ inverse % P)
        starts.append(gauge @ start % P)
    return LinearCycle(tuple(transformed), tuple(views)), tuple(starts)


def rotate(pair):
    system, starts = pair
    return LinearCycle(system.transitions[1:]+system.transitions[:1],
                       system.observations[1:]+system.observations[:1]), starts[1:]+starts[:1]


def benchmark():
    learned = [(f"motif-{i}",source(i)) for i in range(12)]
    clock = perf_counter_ns()
    indexed = defaultdict(list)
    forms = {}
    for name, motif in learned:
        signature = observable_signature(*motif)
        indexed[signature.digest()].append(name)
        forms[name] = signature
    construction = perf_counter_ns()-clock
    queries = [(f"alternative-{i}-{j}",name,alternate(motif,32*i+j,1+j%3,1+j%2))
               for i,(name,motif) in enumerate(learned) for j in range(4)]
    queries.extend((f"unseen-{i}",None,source(200+i)) for i in range(12))
    rows = []
    for name, expected, circuit in queries:
        began = perf_counter_ns()
        signature = observable_signature(*circuit)
        candidates = [key for key in indexed[signature.digest()] if forms[key]==signature]
        lookup = perf_counter_ns()-began
        began = perf_counter_ns()
        reference = [key for key, motif in learned if equivalent(circuit,motif)]
        scan = perf_counter_ns()-began
        assert candidates == reference == ([expected] if expected else [])
        assert verify_signature(*circuit,signature)
        rows.append({"system":name, "matched":expected, "key":signature.digest(),
                     "states":len(circuit[0].transitions[0]), "native_period":len(circuit[1]),
                     "observable_period":len(signature.phases),
                     "observable_orders":[x.dimension for x in signature.phases],
                     "signature_and_lookup_ns":lookup,"exhaustive_pairwise_ns":scan})
    return {"format":"visuaml-periodic-observable-signature-v1",
            "modulus":P, "index_build_ns":construction,
            "reference_signatures":[{"name":name,"key":x.digest(),"form":asdict(x)} for name,x in forms.items()],
            "queries":rows,
            "summary":{"matched":sum(r["matched"] is not None for r in rows),"unknown":sum(r["matched"] is None for r in rows),
                       "median_signature_and_lookup_ns":float(np.median([r["signature_and_lookup_ns"] for r in rows])),
                       "median_exhaustive_pairwise_ns":float(np.median([r["exhaustive_pairwise_ns"] for r in rows]))}}


class CanonicalTests(unittest.TestCase):
    def test_hidden_gauge_nuisance_and_clock_repetition(self):
        for seed in range(10):
            pair = source(seed)
            changed = alternate(pair,seed,3,3)
            first = observable_signature(*pair)
            self.assertEqual(first, observable_signature(*changed))
            self.assertTrue(verify_signature(*changed, first))

    def test_key_agrees_with_pairwise_oracle_across_prime_fields(self):
        rng = np.random.default_rng(1950)
        for prime in (2, 3, 17):
            for _ in range(20):
                left, right = [], []
                for domain in (left, right):
                    width, period = map(int, rng.integers(1,4,size=2))
                    domain.extend((LinearCycle(tuple(rng.integers(0,prime,size=(width,width)) for _ in range(period)),
                                               tuple(rng.integers(0,prime,size=(1,width)) for _ in range(period))),
                                   tuple(rng.integers(0,prime,size=(width,1)) for _ in range(period))))
                first = observable_signature(*left, modulus=prime)
                second = observable_signature(*right, modulus=prime)
                self.assertEqual(first == second, equivalent(left, right, modulus=prime))

    def test_phase_anchor_scope(self):
        x=source(0)
        normal=observable_signature(*x)
        rotated=observable_signature(*rotate(x))
        self.assertNotEqual(normal,rotated)
        self.assertEqual(normal.phase_independent_key(),rotated.phase_independent_key())
        self.assertFalse(equivalent(x,rotate(x)))

    def test_late_difference_and_independent_check(self):
        order=15
        action=np.diag(np.ones(order-1,dtype=np.int64),-1)
        read=np.eye(order,dtype=np.int64)[-1:]
        pulse=np.eye(order,dtype=np.int64)[:,:1]
        target=LinearCycle((action,),(read,))
        zero=LinearCycle((np.zeros((1,1),dtype=np.int64),),(np.zeros((1,1),dtype=np.int64),))
        zero_start=np.ones((1,1),dtype=np.int64)
        signature=observable_signature(target,(pulse,),modulus=65521)
        low=observable_signature(zero,(zero_start,),modulus=65521)
        proof=certify_periodic(target,zero,pulse,zero_start,modulus=65521)
        self.assertEqual(proof.divergence.step,14)
        self.assertTrue(verify_divergence(target,zero,pulse,zero_start,proof,modulus=65521))
        self.assertNotEqual(signature,low)
        self.assertTrue(verify_signature(target,(pulse,),signature))
        self.assertFalse(verify_signature(target,(pulse,),low))
        changed=replace(signature.phases[0],observation=(tuple([1]*order),))
        self.assertFalse(verify_signature(target,(pulse,),replace(signature,phases=(changed,))))

    def test_labels_and_arithmetic_remain_anchored(self):
        pair=source(4)
        first=observable_signature(*pair)
        reverse=(pair[0],tuple(x[:,::-1] for x in pair[1]))
        self.assertNotEqual(first,observable_signature(*reverse))
        self.assertNotEqual(first,observable_signature(*pair,modulus=19))
        with self.assertRaises(ValueError):
            observable_signature(*pair,modulus=21)

    def test_zero_and_transient_forms(self):
        zero=LinearCycle((np.zeros((1,1),dtype=np.int64),)*4,(np.zeros((2,1),dtype=np.int64),)*4)
        start=(np.ones((1,2),dtype=np.int64),)*4
        signature=observable_signature(zero,start)
        self.assertEqual(len(signature.phases),1)
        self.assertEqual(signature.phases[0].dimension,0)
        self.assertTrue(verify_signature(zero,start,signature))
        transient=LinearCycle((np.zeros((1,1),dtype=np.int64),),(np.ones((1,1),dtype=np.int64),))
        transient_start=(np.ones((1,1),dtype=np.int64),)
        self.assertEqual(observable_signature(transient,transient_start).phases[0].transition,((0,),))


def stable(report):
    return {"format":report["format"],"reference_signatures":report["reference_signatures"],
            "queries":[{k:v for k,v in row.items() if not k.endswith("_ns")} for row in report["queries"]]}


def main():
    parser=ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--reload",action="store_true")
    opts=parser.parse_args()
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(CanonicalTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if opts.write or opts.reload:
        report=benchmark()
        if opts.write:
            OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
        if opts.reload:
            assert json.loads(json.dumps(stable(report)))==stable(json.loads(OUT.read_text(encoding="utf-8")))
            print("Reproduced canonical forms and retrieved matches.")
        print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
