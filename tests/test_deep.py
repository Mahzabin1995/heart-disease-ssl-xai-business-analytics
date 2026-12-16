import importlib.util
import unittest
import numpy as np

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed")
class DeepTests(unittest.TestCase):
    def test_shapes_losses_gradients(self):
        import torch
        from heartssl.model import SimCLR,Classifier,augment,nt_xent,focal_loss
        from heartssl.data import CATS
        x=torch.randn(8,11)
        for v in ("dense","enhanced"):
            m=SimCLR(v)
            a,b=augment(x),augment(x)
            for k in CATS: self.assertTrue(torch.equal(x[:,k],a[:,k]))
            z1,z2=m(a),m(b)
            self.assertEqual(tuple(z1.shape),(8,64))
            loss=nt_xent(z1,z2); self.assertTrue(torch.isfinite(loss)); loss.backward()
            c=Classifier(m.encoder)
            logits=c(x); self.assertEqual(tuple(logits.shape),(8,2))
            fl=focal_loss(logits,torch.tensor([0,1]*4)); self.assertTrue(torch.isfinite(fl))
            fl.backward()
    def test_short_training(self):
        from heartssl.data import synthetic,split_data
        from heartssl.train import train,TrainConfig,predict
        s=split_data(synthetic(100)); x,y=s.xy("train"); xv,yv=s.xy("val")
        for v in ["dense","enhanced"]:
            m,h=train(x,y,xv,yv,TrainConfig(pre_epochs=1,fin_epochs=1,pre_batch=16,
                                            fin_batch=16,variant=v))
            self.assertEqual(len(h["pretrain"]),1)
            p=predict(m,xv)
            self.assertEqual(len(p),len(xv)); self.assertTrue(np.isfinite(p).all())

@unittest.skipUnless(importlib.util.find_spec("shap"),"SHAP not installed")
class ShapTests(unittest.TestCase):
    def test_local_additivity(self):
        from heartssl.explain import kernel_shap
        r=np.random.default_rng(42)
        x=r.normal(size=(20,11))
        fn=lambda a: .5+.1*np.tanh(a[:,0])
        imp,local=kernel_shap(fn,x[:15],x[15:],background_size=5,
                             explain_size=2,nsamples=64)
        self.assertEqual(len(imp),11)
        self.assertLess(np.abs(local.additivity_error).max(),1e-5)
