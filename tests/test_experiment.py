import unittest
import numpy as np
from experiment import MLP, Memory, load_data, split_train, metrics


class ExperimentTests(unittest.TestCase):
    def test_gradients_against_finite_difference(self):
        m = MLP(12, (3, 5, 4, 2))
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(5, 3)), np.array([0, 1, 0, 0, 1])
        _, analytic = m.loss_grads(x, y)
        for k,p in enumerate(m.params):
            for j in rng.choice(p.size, min(8,p.size), replace=False):
                v = p.flat[j]
                p.flat[j] = v+1e-5
                plus = m.loss_grads(x,y)[0]
                p.flat[j] = v-1e-5
                minus = m.loss_grads(x,y)[0]
                p.flat[j] = v
                self.assertAlmostEqual(analytic[k].flat[j], (plus-minus)/2e-5, places=6)

    def test_overfit_small_real_batch(self):
        raw,y,_,_ = load_data()
        tr,_ = split_train(y)
        ids = np.concatenate([tr[y[tr]==c][:3] for c in range(10)])
        x = raw[ids]/16.0
        m = MLP(0)
        first = m.loss_grads(x,y[ids])[0]
        for _ in range(250):
            m.step(x,y[ids],0.003)
        self.assertTrue(np.array_equal(m.predict(x),y[ids]))
        self.assertLess(m.loss_grads(x,y[ids])[0],first/20)

    def test_split_and_memory_have_no_validation_leakage(self):
        raw,y,_,_ = load_data()
        tr,va = split_train(y)
        self.assertFalse(np.intersect1d(tr,va).size)
        self.assertEqual(len(tr)+len(va),len(y))
        for policy in ("fifo","reservoir","balanced"):
            memory = Memory(policy,100,10)
            for task in range(5):
                memory.update(tr[y[tr]//2==task],y)
                self.assertLessEqual(len(memory.ids),100)
                self.assertFalse(np.intersect1d(memory.ids,va).size)
                self.assertTrue(np.all(y[memory.ids]//2<=task))
            if policy == "balanced":
                self.assertEqual(np.bincount(y[memory.ids],minlength=10).tolist(),[10]*10)

    def test_reservoir_not_recent_only(self):
        counts = np.zeros(100)
        for seed in range(500):
            memory = Memory("reservoir",10,seed)
            memory.update(np.arange(100),np.zeros(100,dtype=int))
            counts[memory.ids] += 1
        # Broad deterministic sanity bound; catches FIFO and off-by-one implementations.
        self.assertLess(abs(counts[:50].sum()-counts[50:].sum()),400)
        self.assertGreater(counts.min(),20)

    def test_forgetting_definition(self):
        result = metrics([[.9,0,0],[.8,.9,0],[.5,.7,.95]])
        self.assertAlmostEqual(result["forgetting"],.3)
        self.assertAlmostEqual(result["final_accuracy"],(.5+.7+.95)/3)


if __name__ == "__main__":
    unittest.main()
